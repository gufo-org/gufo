#ifndef GUFO_SERVING_LAUNCH_SERVE_LAUNCH_HPP_
#define GUFO_SERVING_LAUNCH_SERVE_LAUNCH_HPP_

// `gufo serve` after its command line is parsed: one plain configuration in,
// one exit status out. The CLI (src/cli/serve) parses options and prints
// help; everything from validating the parsed values to the HTTP server's
// last request runs here. The configuration holds only strings, numbers,
// enums and lists, so a front end in another language can fill it.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/runtime/sampling/sampling.hpp"
#include "src/runtime/sampling/text_sampling_defaults.hpp"
#include "src/serving/text/inference_backend.hpp"
#include "src/serving/vision/image_service.hpp"

namespace gufo::server {

/// Listener, limit and logging options every modality shares.
struct ServeServerConfig {
  std::string host = "127.0.0.1";
  int port = 8080;
  std::size_t session_count = 1;
  std::size_t max_connections = 16;
  std::size_t max_request_body_bytes =
      static_cast<std::size_t>(8) * 1024 * 1024;
  /// `-v/--verbose`: shorthand for `--log-level=debug`.
  bool verbose = false;
  /// `--log-level`, when given. Together with `verbose` it is a conflict.
  std::optional<LogLevel> log_level;
};

/// Provider-declared options as captured on the command line: tokens in
/// `ext::ParseOptions` form for `command`.
struct ServeProviderOptions {
  std::string command;
  std::vector<std::string> tokens;
};

/// `gufo serve llm`.
struct TextServeConfig {
  std::string model;
  std::vector<std::string> served_model_names;
  std::uint32_t max_context = 0;
  std::int64_t max_tokens = -1;
  sampling::SamplingConfig sampling;
  /// The sampling options the command line set explicitly.
  sampling::SamplingOverrides sampling_supplied;
  std::string reasoning_mode = "auto";
  std::string reasoning_effort = "auto";
  std::string preserve_thinking = "auto";
  std::int64_t reasoning_budget = -1;
  /// `--speculative`; empty when not given.
  std::string speculative_backend;
  std::string dflash_model_path;
  std::string dspark_model_path;
  std::string mtp_model_path;
  std::string vision_model_path;
  std::size_t max_pending_requests = 16;
  /// Already defaulted to `max_pending_requests` when not given.
  std::size_t max_pending_requests_per_client = 16;
  std::uint64_t request_timeout_ms = 0;
  std::uint64_t stall_timeout_ms = 0;
  std::size_t max_output_bytes = kDefaultMaxOutputBytes;
  std::size_t max_buffered_output_bytes = kDefaultMaxBufferedOutputBytes;
  std::size_t max_buffered_output_bytes_total =
      kDefaultMaxBufferedOutputBytesTotal;
  TextRunnerRamCacheOptions cache_ram;
  std::filesystem::path cache_disk_directory;
  std::size_t cache_disk_bytes =
      TextRunnerDiskCacheOptions::kDefaultCapacityBytes;
  std::size_t cache_disk_staging_bytes = 0;
  bool log_progress = false;
  bool enable_yarn = false;
  std::string trace_path;
  /// Deprecated options given on the command line; each is logged and
  /// ignored.
  bool prefill_chunk_given = false;
  bool draft_tokens_given = false;
  bool min_draft_tokens_given = false;
  bool draft_policy_given = false;
  /// `--version` text the server reports for the loaded artifact.
  std::string served_version;
};

/// `gufo serve video`.
struct VideoServeConfig {
  std::filesystem::path model;
  std::filesystem::path root = "video-jobs";
  std::filesystem::path manifest;
  std::uint64_t ttl_seconds = 3600;
  std::vector<std::string> served_model_names;
};

/// `gufo serve image`.
struct ImageServeConfig {
  std::filesystem::path model;
  std::vector<std::string> served_model_names;
  ImageLoraOptions loras;
};

/// `gufo serve tts` and `gufo serve asr`.
struct SpeechServeConfig {
  bool tts = false;
  std::filesystem::path model;
  std::filesystem::path mmproj;
  std::size_t context = 0;
  std::vector<std::string> served_model_names;
  /// `--voice NAME=PATH`, in command-line order.
  std::vector<std::pair<std::string, std::string>> voice_specs;
  /// `--voice-text NAME=TEXT|PATH`.
  std::map<std::string, std::string> voice_text_specs;
  /// `--voice-lang NAME=LANGUAGE`.
  std::map<std::string, std::string> voice_lang_specs;
};

/// `gufo serve embedding`.
struct EmbeddingServeConfig {
  std::filesystem::path model;
  std::vector<std::string> served_model_names;
  std::string default_prompt_name;
};

/// `gufo serve decision`.
struct DecisionServeConfig {
  std::filesystem::path model;
  std::filesystem::path mmproj;
  std::vector<std::string> served_model_names;
  std::size_t context = 8192;
};

/// `gufo serve rerank`.
struct RerankServeConfig {
  std::filesystem::path model;
  std::vector<std::string> served_model_names;
};

using ServeModalityConfig =
    std::variant<TextServeConfig, VideoServeConfig, ImageServeConfig,
                 SpeechServeConfig, EmbeddingServeConfig, DecisionServeConfig,
                 RerankServeConfig>;

struct ServeConfig {
  ServeServerConfig server;
  ServeProviderOptions provider_options;
  ServeModalityConfig modality;
};

struct ServeResult {
  int exit_code = 0;
  /// The front end prints the modality's usage after the error.
  bool print_usage = false;
};

/// Makes stdout and stderr unbuffered and installs the handlers that name a
/// fatal signal or an uncaught exception in the log. Call first, before the
/// command line is parsed.
void PrepareServeProcess();

/// Validates `config`, loads the model and serves until shutdown. Errors are
/// written to stderr as `Error: ...`; exit status 2 is a usage error, 1 a load
/// or start failure, and 75 a lost GPU device. `registry` holds the built-in
/// and installed extensions.
ServeResult RunServer(const ext::Registry& registry, ServeConfig config);

}  // namespace gufo::server

#endif  // GUFO_SERVING_LAUNCH_SERVE_LAUNCH_HPP_
