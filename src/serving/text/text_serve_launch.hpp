#ifndef GUFO_SERVING_TEXT_TEXT_SERVE_LAUNCH_HPP_
#define GUFO_SERVING_TEXT_TEXT_SERVE_LAUNCH_HPP_

// `gufo serve` for the text modality: its configuration and launcher,
// run by `RunServer` (src/serving/launch/serve_launch.hpp).
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "src/runtime/sampling/sampling.hpp"
#include "src/runtime/sampling/text_sampling_defaults.hpp"
#include "src/serving/launch/serve_config.hpp"
#include "src/serving/text/inference_backend.hpp"

namespace gufo::server {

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
  /// --cache-ram-reserve-bytes: host RAM the cache leaves to the OS and
  /// other processes. Missing keeps the default reserve and automatic budget.
  std::optional<std::uint64_t> cache_ram_reserve_bytes;
  std::filesystem::path cache_disk_directory;
  std::size_t cache_disk_bytes =
      TextRunnerDiskCacheOptions::kDefaultCapacityBytes;
  std::size_t cache_disk_staging_bytes = 0;
  /// --cache-disk-metadata-bytes: RAM the disk checkpoint metadata index may
  /// hold. 0 keeps the allowance derived from the RAM-cache budget.
  std::size_t cache_disk_metadata_bytes = 0;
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

class ServeLaunchContext;

/// Validates `config`, parses the provider options and loads the text
/// services into `context`; nullopt when the server should start, or the
/// result to return after the error was reported.
std::optional<ServeResult> LaunchTextServer(ServeLaunchContext& context,
                                            TextServeConfig& config);

}  // namespace gufo::server

#endif  // GUFO_SERVING_TEXT_TEXT_SERVE_LAUNCH_HPP_
