#include "src/serving/text/text_serve_launch.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include "gufo/ext/registry.hpp"
#include "src/platform/os/fs.hpp"
#include "src/platform/os/mapped_file.hpp"
#include "src/runtime/cache/checkpoint_events.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/runtime/logging/trace.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/serving/api/api_routes.hpp"
#include "src/serving/launch/provider_option_selection.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "src/serving/launch/serve_process.hpp"
#include "src/serving/text/inference_backend.hpp"
#include "src/serving/text/sampling_request.hpp"
#include "src/serving/text/speculative_settings.hpp"
#if defined(GUFO_HAS_TP2)
#include "src/platform/os/shutdown_signal.hpp"
#include "src/serving/text/tp_serve.hpp"
#endif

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

#if defined(GUFO_HAS_TP2)
/// A TP rank's SIGINT or SIGTERM. Before its model loaded, either rank exits
/// at once (as a container's PID 1 it would otherwise ignore them); rank 0's
/// server then installs its own handler. Afterwards rank 1 records the first
/// signal, and `run_tp_worker` stops and flushes its store. Every signal is
/// counted: one that arrives while the store flushes abandons the flush.
std::atomic<bool> tp_worker_serving{false};
std::atomic<int> tp_worker_signal{0};
std::atomic<int> tp_worker_signal_count{0};
static_assert(std::atomic<bool>::is_always_lock_free &&
              std::atomic<int>::is_always_lock_free);

void StopTpWorker(int signal) noexcept {
  if (!tp_worker_serving.load(std::memory_order_acquire))
    std::_Exit(0);
  int none = 0;
  (void)tp_worker_signal.compare_exchange_strong(none, signal,
                                                 std::memory_order_acq_rel);
  tp_worker_signal_count.fetch_add(1, std::memory_order_acq_rel);
}

/// Exits the process without teardown, which could wait on an exchange the
/// peer never ends; a supervisor restarts both ranks.
[[noreturn]] void ExitTpRank(int status) {
  std::cerr.flush();
  std::fflush(nullptr);
  std::_Exit(status);
}

/// `--tp-transport` as given; unset without it, for rank 0 to choose while
/// the ranks pair (DecideTpTransport): rdma when they select an RDMA device
/// pair, named or by cable, so control frames avoid the TCP link's stalls.
std::optional<TpTransport> TpTransportRequested(const TextServeConfig& config) {
  if (config.tp_transport.empty())
    return std::nullopt;
  return config.tp_transport == "rdma" ? TpTransport::kRdma : TpTransport::kTcp;
}

/// Pairs this rank with its peer; null after reporting why.
std::shared_ptr<TpServePair> PairTp(const TextServeConfig& config) {
  TpServeOptions options{
      .world_size = config.tp_world_size,
      .rank = config.tp_rank,
      .bind = config.tp_bind,
      .peer = config.tp_peer,
      .transport = TpTransportRequested(config),
      .rdma_device = config.tp_rdma_device,
      .rdma_port = static_cast<std::uint8_t>(config.tp_rdma_port),
      .gid_index = config.tp_gid_index,
  };
  std::string token_error;
  auto token = ReadTpTokenFile(config.tp_token_file, &token_error);
  if (!token) {
    std::cerr << "Error: " << token_error << "\n";
    return nullptr;
  }
  options.token = std::move(*token);
  // Rank 1's disk tier: a previous rank 1 may still be finishing its writes
  // there. Wait for it before pairing, so this one never loads its model
  // beside one still holding the same host's memory.
  std::shared_ptr<const cache::TpPeerStoreLock> peer_store_lock;
  if (config.tp_rank == 1 && !config.cache_disk_directory.empty() &&
      config.cache_disk_bytes > 0) {
    try {
      peer_store_lock = cache::TpPeerStoreLock::Acquire(
          config.cache_disk_directory, kTpPeerStoreLockWait);
    } catch (const std::exception& exception) {
      std::cerr << "Error: " << exception.what() << "\n";
      return nullptr;
    }
  }
  std::string error;
  auto pair = PairTpRanks(options, &error);
  if (pair != nullptr)
    pair->peer_store_lock = std::move(peer_store_lock);
  if (pair == nullptr) {
    std::cerr << "Error pairing TP rank " << config.tp_rank << ": " << error
              << "\n";
    return nullptr;
  }
  // The ranks pair before each loads its model. A peer that exits during the
  // load restarts into a new pairing this rank would join only after its own
  // load failed at the handshake; exit now so the supervisor restarts this
  // rank into the peer's next pairing.
  pair->control->WatchPeerUntilHandshake([](const std::string& reason) {
    Logger::Error("tp",
                  "event=tp_peer_lost phase=load action=exit reason=" + reason);
    ExitTpRank(1);
  });
  return pair;
}

/// Rank 0 of a pair whose peer or link is gone fails every request, so it
/// exits for a supervisor to restart both ranks. Requests that already
/// failed get a moment to deliver their errors. The watch holds the backend
/// only while it checks it; the server stops and joins it (the returned
/// thread) before it releases the backend (`ServeServices::tp_watch`).
[[nodiscard]] std::jthread WatchTpPair(
    std::weak_ptr<InferenceBackend> watched) {
  return std::jthread([watched = std::move(watched)](std::stop_token stop) {
    std::mutex mutex;
    std::condition_variable_any wake;
    const auto wait = [&](std::chrono::milliseconds period) {
      std::unique_lock<std::mutex> lock(mutex);
      return !wake.wait_for(lock, stop, period, [] { return false; }) &&
             !stop.stop_requested();
    };
    while (wait(std::chrono::milliseconds(200))) {
      std::string failure;
      if (const auto backend = watched.lock())
        failure = backend->tp_failure();
      else
        return;
      if (failure.empty())
        continue;
      // Rank 1 leaves when this rank stops: the server's graceful shutdown
      // (draining its disk writes) finishes on its own.
      const auto stopping = [&] {
        if (!ShutdownRequested())
          return false;
        Logger::Info("tp",
                     "event=tp_pair_lost action=none phase=shutdown "
                     "reason=" +
                         failure);
        return true;
      };
      if (stopping())
        return;
      Logger::Error("tp", "event=tp_pair_lost action=exit reason=" + failure);
      if (!wait(std::chrono::seconds(1)) || stopping())
        return;
      ExitTpRank(1);
    }
  });
}
#endif

}  // namespace

std::optional<std::string> ReadTpTokenFile(const std::filesystem::path& path,
                                           std::string* error) {
  // The handshake's bounds (GUFO_TP_MIN/MAX_TOKEN_BYTES in tp_wire.h).
  constexpr std::size_t kMinBytes = 32;
  constexpr std::size_t kMaxBytes = 4096;
  const auto name = "--tp-token-file '" + path.string() + "'";
  // A FIFO would block the open below; the opened file is checked again.
  std::error_code status_error;
  if (!std::filesystem::is_regular_file(path, status_error)) {
    *error = "cannot read " + name;
    return std::nullopt;
  }
  const auto file = platform::OpenReadFile(path);
  if (!platform::FileValid(file)) {
    *error = "cannot read " + name;
    return std::nullopt;
  }
  struct Close {
    platform::PlatformFile file;
    ~Close() { platform::CloseFile(file); }
  } close{file};
  // The token is the pair's only secret: the file this rank opened must be
  // its user's and carry no group or other permission bits.
  platform::FileInfo info{};
  std::error_code stat_error;
  if (!platform::Stat(file, &info, stat_error) || !info.regular) {
    *error = "cannot read " + name;
    return std::nullopt;
  }
  if (!platform::OwnerOnly(info, 0077)) {
    *error =
        name + " must belong to this user and be private to it (chmod 600)";
    return std::nullopt;
  }
  // One byte past the longest token, so a longer file is refused without
  // reading all of it.
  std::string token(kMaxBytes + 1, '\0');
  std::size_t read = 0;
  while (read < token.size()) {
    const auto got = platform::ReadFileAt(file, token.data() + read,
                                          token.size() - read, read);
    if (got == 0)
      break;
    read += got;
  }
  token.resize(read);
  if (token.size() < kMinBytes || token.size() > kMaxBytes) {
    *error = name + " must hold 32 to 4096 bytes";
    return std::nullopt;
  }
  return token;
}

std::string CheckTpOptions(const TextServeConfig& config,
                           std::string_view http_host, int http_port) {
  if (config.tp_world_size == 1) {
    // Any other `--tp-*` option, even one given with its default value, means
    // the operator meant a pair.
    const bool given =
        config.tp_options_given || config.tp_rank != 0 ||
        !config.tp_bind.empty() || !config.tp_peer.empty() ||
        !config.tp_token_file.empty() || !config.tp_transport.empty() ||
        !config.tp_rdma_device.empty() || config.tp_rdma_port != 1 ||
        config.tp_gid_index.has_value();
    return given ? "--tp-* options need --tp-world-size 2" : "";
  }
  // The one place that says which world sizes exist.
  if (config.tp_world_size != 2)
    return "--tp-world-size must be 1 or 2";
  if (config.tp_rank >= config.tp_world_size)
    return "--tp-rank must be 0 or 1";
  if (config.tp_rank == 0 &&
      (config.tp_bind.empty() || !config.tp_peer.empty()))
    return "TP rank 0 takes --tp-bind ADDR:PORT and no --tp-peer";
  if (config.tp_rank == 1 &&
      (config.tp_peer.empty() || !config.tp_bind.empty()))
    return "TP rank 1 takes --tp-peer HOST:PORT and no --tp-bind";
#if defined(GUFO_HAS_TP2)
  // Rank 0 also listens on PORT+1 and PORT+2.
  std::string host;
  std::uint16_t port = 0;
  if (!SplitTpAddress(config.tp_rank == 0 ? config.tp_bind : config.tp_peer,
                      &host, &port) ||
      port > 65533)
    return config.tp_rank == 0
               ? "--tp-bind needs ADDR:PORT, with PORT from 1 to 65533"
               : "--tp-peer needs HOST:PORT, with PORT from 1 to 65533";
  // A wildcard address shares its ports with every other address.
  const auto wildcard = [](std::string_view address) {
    return address.empty() || address == "0.0.0.0" || address == "::" ||
           address == "*";
  };
  if (config.tp_rank == 0 && http_port >= port && http_port <= port + 2 &&
      (http_host == host || wildcard(http_host) || wildcard(host)))
    return "--port " + std::to_string(http_port) +
           " is one of the pair's ports, " + std::to_string(port) + " to " +
           std::to_string(port + 2) + " from --tp-bind";
#endif
  if (config.tp_token_file.empty())
    return "TP=2 requires --tp-token-file";
  if (!config.tp_transport.empty() && config.tp_transport != "tcp" &&
      config.tp_transport != "rdma")
    return "--tp-transport must be tcp or rdma";
  if (config.tp_rdma_port == 0 || config.tp_rdma_port > 255)
    return "--tp-rdma-port must be between 1 and 255";
  if (config.tp_gid_index.has_value() && *config.tp_gid_index > 255)
    return "--tp-gid-index must be at most 255";
  if (config.lora.Requested() || config.lora.init_without_apply)
    return "TP=2 does not serve LoRA adapters yet";
  return {};
}

std::optional<ServeResult> LaunchTextServer(ServeLaunchContext& context,
                                            TextServeConfig& config) {
  if (!context.PrepareServerOptions("llm")) {
    return ServeResult{.exit_code = 2};
  }
  const bool check_only = context.check_only();
  // Before any runner samples the host for its cache budget.
  mem::SetHostReserveBytes(config.cache_ram_reserve_bytes);
  // Every text runner declares a scheduling profile and the host splits
  // prompt passes beside decoders by layers.
  if (config.prefill_chunk_given && !check_only) {
    Logger::Warn("scheduling",
                 "event=deprecated_option option=--prefill-chunk "
                 "action=ignored reason=layered_prefill");
  }
  // Each model sets its draft settings (TextSpeculativeDefaults).
  for (const auto& [option, given] :
       {std::pair{"--draft-tokens", config.draft_tokens_given},
        std::pair{"--min-draft-tokens", config.min_draft_tokens_given},
        std::pair{"--draft-policy", config.draft_policy_given}}) {
    if (given && !check_only) {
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
  // Before the model loads, so its cache reports every checkpoint.
  if (config.cache_events && !check_only)
    cache::CheckpointEventLog::SetActive(
        std::make_shared<cache::CheckpointEventLog>());
  // Opened before the model loads, so an unwritable path fails at once
  // instead of after the weights are resident.
  if (!config.trace_path.empty()) {
    if (const auto error = Trace::Open(config.trace_path)) {
      std::cerr << "Error: cannot open --trace file '" << config.trace_path
                << "': " << *error << "\n";
      return ServeResult{.exit_code = 2};
    }
    if (!check_only)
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
    speculative_backend = ImpliedSpeculativeBackend(config.mtp_model_path,
                                                    config.dflash_model_path,
                                                    config.dspark_model_path);
  }
  if (speculative_backend.empty() || speculative_backend == "off") {
    speculative_config.backend = TextSpeculativeBackend::kDisabled;
    speculative_config.off = speculative_backend == "off";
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
  // A GGUF that carries its own MTP block drafts from itself, as bench and
  // prompt do. Anything that is not a readable GGUF file is left to the runner.
  if (speculative_config.backend == TextSpeculativeBackend::kMtp) {
    speculative_config.draft_model_path = DefaultMtpModelPathForFile(
        "mtp", config.model, speculative_config.draft_model_path);
  }
  if (const auto tp_error =
          CheckTpOptions(config, context.server().host, context.server().port);
      !tp_error.empty()) {
    std::cerr << "Error: " << tp_error << "\n";
    return ServeResult{.exit_code = 2};
  }
  if (check_only)
    return ServeResult{.exit_code = 0};
  const bool tp = config.tp_world_size == 2;
  const bool tp_worker = tp && config.tp_rank == 1;
  // The disk snapshot tier is walked during load, which can take minutes,
  // and a TP=2 rank 0 first waits for rank 1 to pair. Answer 503 `Loading
  // model` on the port meanwhile, as llama-server does, so supervisors see a
  // loading server rather than a refused connection. A TP=2 rank 1 never
  // serves HTTP.
  std::optional<LoadingResponder> loading;
  if (!tp_worker)
    loading.emplace(context.server().host, context.server().port);
#if defined(GUFO_HAS_TP2)
  // SIGINT or SIGTERM stop either rank at once while it pairs and loads
  // (`StopTpWorker`): rank 0 until the server installs its own handler as
  // it starts serving, rank 1, which serves nothing, until it flushed its
  // store.
  std::optional<platform::ShutdownSignalGuard> tp_worker_signals;
  if (tp)
    tp_worker_signals.emplace(&StopTpWorker);
  std::shared_ptr<TpServePair> tp_pair;
  if (tp) {
    tp_pair = PairTp(config);
    if (tp_pair == nullptr)
      return ServeResult{.exit_code = 1};
  }
#else
  if (tp) {
    std::cerr << "Error: this build has no TP=2 support\n";
    return ServeResult{.exit_code = 2};
  }
#endif
  std::string err;
  ModelLoadLog load_log("text", config.model);
  TextSpeculativeConfig loaded_speculative = speculative_config;
  // A provider that declares `serving.hip: false` drives the GPU through its
  // own runtime, which cannot share the device with HIP in one process: the
  // server then makes no HIP call at all.
  bool provider_uses_hip = true;
  auto& backend = context.services().backend;
  backend = std::make_shared<InferenceBackend>();
#if defined(GUFO_HAS_TP2)
  backend->set_tp_pair(tp_pair);
#endif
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
      },
      speculative_config,
      TextDiskCacheConfig{
          .directory = config.cache_disk_directory,
          .capacity_bytes = config.cache_disk_bytes,
          .staging_capacity_bytes = config.cache_disk_staging_bytes,
          .model_artifact_fingerprint = {},
          .max_age = config.cache_disk_max_age,
      },
      config.vision_model_path, config.cache_ram, config.enable_yarn,
      [&](const ext::TextProvider& provider, const core::GgufReader*,
          ext::TextRunnerOptions* options, std::string* error) {
        try {
          options->lora = config.lora;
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
        if (loading)
          loading->SetProgress(progress, message);
      });
  if (loading)
    loading->stop();
  if (!load_ok) {
    std::cerr << "Error loading model '" << config.model << "': " << err
              << "\n";
    // A failed load leaves the peer waiting in the pairing.
    if (tp) {
#if defined(GUFO_HAS_TP2)
      ExitTpRank(1);
#endif
    }
    return ServeResult{.exit_code = 1};
  }
#if defined(GUFO_HAS_TP2)
  if (tp_worker) {
    load_log.Complete(
        "model=" + backend->model_id() + " tp_rank=1 sessions=" +
            std::to_string(context.server().session_count) +
            " context_tokens=" + std::to_string(backend->max_context()),
        provider_uses_hip);
    // A signal from here on stops the worker loop (from this thread, not
    // the handler) so the store below is flushed.
    tp_worker_serving.store(true, std::memory_order_release);
    std::jthread signal_watcher([&backend](std::stop_token stop) {
      while (!stop.stop_requested()) {
        if (tp_worker_signal.load(std::memory_order_acquire) != 0) {
          backend->stop_tp_worker();
          return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
    });
    std::string worker_error;
    const bool goodbye = backend->run_tp_worker(&worker_error);
    signal_watcher.request_stop();
    signal_watcher.join();
    const int signal = tp_worker_signal.load(std::memory_order_acquire);
    // Rank 0 stopped, the pair broke, or a signal stopped this rank. Rank
    // 0's disk entries may refer to halves still being written; the writes
    // touch only local files, so they cannot hang on the peer.
    // A clean stop (rank 0's goodbye or a signal) exits 0, so a supervisor
    // that restarts on failure does not; a lost peer exits 1.
    const bool clean = goodbye || signal != 0;
    if (goodbye)
      Logger::Info("tp", "event=tp_worker_stopped reason=goodbye");
    else if (signal != 0)
      Logger::Info("tp",
                   "event=tp_worker_stopped signal=" + std::to_string(signal));
    else
      Logger::Error("tp", "event=tp_worker_stopped reason=" + worker_error);
    {
      // A signal during the flush (a second one after a signal, or one
      // after the goodbye) means stop now: the halves not yet written miss
      // after the restart. Only the signal that stopped the worker, the
      // first one counted, is not one: another that arrived since counts.
      const int seen = signal != 0 ? 1 : 0;
      std::jthread abandon([seen](std::stop_token stop) {
        while (!stop.stop_requested()) {
          if (tp_worker_signal_count.load(std::memory_order_acquire) > seen) {
            Logger::Warn("tp",
                         "event=tp_peer_store_flush_abandoned "
                         "reason=signal");
            ExitTpRank(1);
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
      });
      if (!backend->finish_tp_store(goodbye))
        Logger::Warn("tp", "event=tp_peer_store_flush_incomplete");
    }
    ExitTpRank(clean ? 0 : 1);
  }
  if (tp)
    context.services().tp_watch = WatchTpPair(backend);
#endif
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
