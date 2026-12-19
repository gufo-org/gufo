#ifndef GUFO_SERVING_TEXT_TEXT_SERVE_LAUNCH_HPP_
#define GUFO_SERVING_TEXT_TEXT_SERVE_LAUNCH_HPP_

// `gufo serve` for the text modality: its configuration and launcher,
// run by `RunServer` (src/serving/launch/serve_launch.hpp).
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/runtime/sampling/sampling.hpp"
#include "src/runtime/sampling/text_sampling_defaults.hpp"
#include "src/serving/launch/serve_config.hpp"
#include "src/serving/text/inference_backend.hpp"

namespace gufo::server {

/// `gufo serve llm`.
struct TextServeConfig {
  std::string model;
  ext::TextLoraOptions lora;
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
  /// --cache-disk-max-age; zero keeps disk checkpoints until space is needed.
  std::chrono::seconds cache_disk_max_age{0};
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
  /// TP=2 (`--tp-*`): two hosts each hold half of the model's split weights.
  /// Rank 0 serves HTTP; rank 1 runs rank 0's model calls and serves nothing.
  std::uint32_t tp_world_size = 1;
  std::uint32_t tp_rank = 0;
  /// Rank 0: `ADDR:PORT` it listens on (PORT to PORT+2).
  std::string tp_bind;
  /// Rank 1: rank 0's `HOST:PORT`.
  std::string tp_peer;
  /// The pair's shared secret: the whole file, at least 32 random bytes.
  std::filesystem::path tp_token_file;
  /// How the control and bulk connections carry their frames: tcp, rdma, or
  /// empty when `--tp-transport` was not given (see TpTransportName).
  std::string tp_transport;
  std::string tp_rdma_device;
  std::uint32_t tp_rdma_port = 1;
  std::optional<std::uint32_t> tp_gid_index;
  /// Any `--tp-*` option other than `--tp-world-size` was given, even with
  /// its default value: refused without `--tp-world-size 2`.
  bool tp_options_given = false;
};

class ServeLaunchContext;

/// Validates `config`, parses the provider options and loads the text
/// services into `context`; nullopt when the server should start, or the
/// result to return after the error was reported.
std::optional<ServeResult> LaunchTextServer(ServeLaunchContext& context,
                                            TextServeConfig& config);

/// Checks `config`'s `--tp-*` options (and what TP=2 refuses beside them)
/// before anything pairs or loads: a usage error message, or empty. Rank 0's
/// HTTP `host` and `port`, when given (a nonzero port), must not take one of
/// the pair's ports.
[[nodiscard]] std::string CheckTpOptions(const TextServeConfig& config,
                                         std::string_view http_host = {},
                                         int http_port = 0);

/// The transport the pair's control and bulk connections use: `--tp-transport`
/// when given, otherwise rdma when `--tp-rdma-device` names a device (frames
/// over it avoid the TCP control link's stalls) and tcp without one.
[[nodiscard]] std::string_view TpTransportName(const TextServeConfig& config);

/// Reads the pair's token from `path` (`--tp-token-file`). Like ssh with a
/// private key, it refuses a file another user owns or with any group or
/// other permission bits, checked on the file it opened (no owner check on
/// Windows yet: `platform::OwnerOnly`), and a token outside the handshake's
/// 32 to 4096 bytes, reading no more than one byte past that. Nullopt with
/// `error` set when it refuses.
[[nodiscard]] std::optional<std::string> ReadTpTokenFile(
    const std::filesystem::path& path, std::string* error);

}  // namespace gufo::server

#endif  // GUFO_SERVING_TEXT_TEXT_SERVE_LAUNCH_HPP_
