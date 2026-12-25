// The C++ side of the launch the gufo-text-launch crate runs: it loads the
// model, answers on the port meanwhile and runs a TP=2 rank.
#include "src/serving/text/launch/cpp/text_serve_launch.hpp"

#include <gufo/text_launch.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/runtime/cache/checkpoint_events.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/runtime/logging/trace.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/serving/launch/loading_responder.hpp"
#include "src/serving/launch/provider_option_selection.hpp"
#include "src/serving/launch/serve_host/cpp/serve_host.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "src/serving/launch/serve_process.hpp"
#include "src/serving/text/inference_backend.hpp"
#include "src/serving/text/sampling_request.hpp"
#include "src/serving/text/speculative_settings.hpp"
#if defined(GUFO_HAS_TP2)
#include "src/platform/os/shutdown_signal.hpp"
#include "src/serving/text/launch/cpp/tp_launch.hpp"
#include "src/serving/text/tp_serve.hpp"
#endif

namespace gufo::server {
namespace {

std::optional<bool> Choice(GufoTextChoice choice) {
  if (choice == GUFO_TEXT_AUTO)
    return std::nullopt;
  return choice == GUFO_TEXT_ON;
}

std::optional<ReasoningEffort> Effort(GufoTextEffort effort) {
  switch (effort) {
    case GUFO_TEXT_EFFORT_AUTO:
      return std::nullopt;
    case GUFO_TEXT_EFFORT_MINIMAL:
      return ReasoningEffort::kMinimal;
    case GUFO_TEXT_EFFORT_LOW:
      return ReasoningEffort::kLow;
    case GUFO_TEXT_EFFORT_MEDIUM:
      return ReasoningEffort::kMedium;
    case GUFO_TEXT_EFFORT_HIGH:
      return ReasoningEffort::kHigh;
    case GUFO_TEXT_EFFORT_XHIGH:
      return ReasoningEffort::kXHigh;
    case GUFO_TEXT_EFFORT_MAX:
      return ReasoningEffort::kMax;
  }
  return std::nullopt;
}

TextSpeculativeBackend DraftBackend(GufoTextDrafter drafter) {
  switch (drafter) {
    case GUFO_TEXT_DRAFTER_NONE:
      break;
    case GUFO_TEXT_DRAFTER_DFLASH:
      return TextSpeculativeBackend::kDFlash;
    case GUFO_TEXT_DRAFTER_DSPARK:
      return TextSpeculativeBackend::kDSpark;
    case GUFO_TEXT_DRAFTER_MTP:
      return TextSpeculativeBackend::kMtp;
  }
  return TextSpeculativeBackend::kDisabled;
}

/// One launch: what the callbacks of GufoTextHost keep.
class TextLaunch {
public:
  TextLaunch(ServeLaunchContext& context, const TextServeConfig& config)
      : context_(context),
        config_(config),
        serve_host_(context,
                    [this](const std::filesystem::path&,
                           const ext::ParsedOptions& options,
                           std::string* text) { return Load(options, text); }),
        failure(serve_host_.failure) {}
  TextLaunch(const TextLaunch&) = delete;
  TextLaunch& operator=(const TextLaunch&) = delete;

  /// Nullopt when the server should start.
  std::optional<ServeResult> Run();

private:
  [[nodiscard]] GufoTextHost host();
  bool Load(const ext::ParsedOptions& provider_options, std::string* text);
  bool Pair();
  void SetDefaults(const GufoTextReasoning& reasoning);
  [[nodiscard]] InferenceBackend& backend() {
    return *context_.services().backend;
  }

  ServeLaunchContext& context_;
  const TextServeConfig& config_;
  ServeHost serve_host_;
  std::string speculative_backend_;
  TextSpeculativeConfig speculative_;
  // A provider that declares `serving.hip: false` drives the GPU through its
  // own runtime, which cannot share the device with HIP in one process: the
  // server then makes no HIP call at all.
  bool provider_uses_hip_ = true;
  std::optional<LoadingResponder> loading_;
#if defined(GUFO_HAS_TP2)
  std::optional<platform::ShutdownSignalGuard> tp_signals_;
  std::shared_ptr<TpServePair> tp_pair_;
#endif

public:
  /// The first exception stops the callbacks of both tables.
  core::ffi::CallbackFailure& failure;
};

GufoTextHost TextLaunch::host() {
  using core::ffi::Call;
  return {
      .context = this,
      .warn =
          [](void* context, GufoServeBytes component,
             GufoServeBytes text) noexcept {
            Call<TextLaunch>(context, [&](TextLaunch&) {
              Logger::Warn(ServeText(component), std::string(ServeText(text)));
            });
          },
      .logs_info = [](void* context) noexcept -> bool {
        return Call<TextLaunch>(context, false, [](TextLaunch&) {
          return Logger::Enabled(LogLevel::kInfo);
        });
      },
      .reserve_host_memory =
          [](void* context) noexcept {
            Call<TextLaunch>(context, [](TextLaunch& self) {
              mem::SetHostReserveBytes(self.config_.cache_ram_reserve_bytes);
            });
          },
      .record_cache_events =
          [](void* context) noexcept {
            Call<TextLaunch>(context, [](TextLaunch&) {
              cache::CheckpointEventLog::SetActive(
                  std::make_shared<cache::CheckpointEventLog>());
            });
          },
      .open_trace = [](void* context, GufoServeWriteFn write,
                       void* write_ctx) noexcept -> bool {
        return Call<TextLaunch>(context, false, [&](TextLaunch& self) {
          const auto error = Trace::Open(self.config_.trace_path);
          if (error) {
            const auto bytes = ServeBytes(*error);
            write(write_ctx, bytes.data, bytes.len);
          }
          return !error;
        });
      },
      .sampling_valid = [](void* context) noexcept -> bool {
        return Call<TextLaunch>(context, false, [](TextLaunch& self) {
          sampling::SamplingConfig validated;
          return !ParseSamplingConfig(json::Value::object(),
                                      self.config_.sampling, &validated);
        });
      },
      .has_own_mtp = [](void* context) noexcept -> bool {
        return Call<TextLaunch>(context, false, [](TextLaunch& self) {
          return !DefaultMtpModelPathForFile("mtp", self.config_.model, "")
                      .empty();
        });
      },
      .split_tp_address = [](void* context, GufoServeBytes address,
                             GufoServeWriteFn write_host, void* write_ctx,
                             std::uint16_t* port) noexcept -> bool {
#if defined(GUFO_HAS_TP2)
        return Call<TextLaunch>(context, false, [&](TextLaunch&) {
          std::string host;
          if (!SplitTpAddress(std::string(ServeText(address)), &host, port))
            return false;
          const auto bytes = ServeBytes(host);
          write_host(write_ctx, bytes.data, bytes.len);
          return true;
        });
#else
        return false;
#endif
      },
      .set_drafter =
          [](void* context, GufoTextDrafter drafter, bool off,
             GufoServeBytes model_path) noexcept {
            Call<TextLaunch>(context, [&](TextLaunch& self) {
              self.speculative_.backend = DraftBackend(drafter);
              self.speculative_.off = off;
              self.speculative_.draft_model_path = ServeText(model_path);
            });
          },
      .start_loading =
          [](void* context) noexcept {
            Call<TextLaunch>(context, [](TextLaunch& self) {
              const auto& server = self.context_.server();
              self.loading_.emplace(server.host, server.port);
            });
          },
      .stop_loading =
          [](void* context) noexcept {
            Call<TextLaunch>(context, [](TextLaunch& self) {
              if (self.loading_)
                self.loading_->stop();
            });
          },
      .pair = [](void* context) noexcept -> bool {
        return Call<TextLaunch>(context, false,
                                [](TextLaunch& self) { return self.Pair(); });
      },
      .fail_rank =
          [](void* context) noexcept {
#if defined(GUFO_HAS_TP2)
            Call<TextLaunch>(context, [](TextLaunch&) { ExitTpRank(1); });
#endif
          },
      .describe =
          [](void* context, GufoTextLoaded* loaded, GufoServeWriteFn write,
             void* write_ctx) noexcept {
            Call<TextLaunch>(context, [&](TextLaunch& self) {
              // Rank 1 of a pair schedules nothing and lists no sessions.
              const auto opened = self.backend().session_states().size();
              const auto asked = self.context_.server().session_count;
              *loaded = {.context_tokens = self.backend().max_context(),
                         .sessions = opened != 0 ? opened : asked.value_or(1),
                         .uses_hip = self.provider_uses_hip_};
              const auto fields = SpeculationLogFields(
                  self.speculative_, self.backend().draft_limit());
              const auto bytes = ServeBytes(fields);
              write(write_ctx, bytes.data, bytes.len);
            });
          },
      .run_worker =
          [](void* context) noexcept {
#if defined(GUFO_HAS_TP2)
            Call<TextLaunch>(
                context, [](TextLaunch& self) { RunTpWorker(self.backend()); });
#endif
          },
      .watch_pair =
          [](void* context) noexcept {
#if defined(GUFO_HAS_TP2)
            Call<TextLaunch>(context, [](TextLaunch& self) {
              auto& services = self.context_.services();
              services.tp_watch = WatchTpPair(services.backend);
            });
#endif
          },
      .set_defaults =
          [](void* context, const GufoTextReasoning* reasoning) noexcept {
            Call<TextLaunch>(context, [&](TextLaunch& self) {
              self.SetDefaults(*reasoning);
            });
          },
  };
}

bool TextLaunch::Pair() {
#if defined(GUFO_HAS_TP2)
  // SIGINT or SIGTERM stop either rank at once while it pairs and loads
  // (`StopTpWorker`): rank 0 until the server installs its own handler as
  // it starts serving, rank 1, which serves nothing, until it flushed its
  // store.
  tp_signals_.emplace(&StopTpWorker);
  tp_pair_ = PairTp(config_);
  return tp_pair_ != nullptr;
#else
  return false;
#endif
}

bool TextLaunch::Load(const ext::ParsedOptions& provider_options,
                      std::string* text) {
  using std::chrono::milliseconds;
  auto& backend = context_.services().backend;
  backend = std::make_shared<InferenceBackend>();
#if defined(GUFO_HAS_TP2)
  backend->set_tp_pair(tp_pair_);
#endif
  const bool loaded = backend->load(
      config_.model, text, config_.max_context,
      context_.server().session_count.value_or(0),
      TextSchedulerPolicy{
          .max_pending_requests = config_.max_pending_requests,
          .max_pending_requests_per_client =
              config_.max_pending_requests_per_client,
          .max_output_bytes_per_request = config_.max_output_bytes,
          .max_buffered_output_bytes_per_request =
              config_.max_buffered_output_bytes,
          .max_buffered_output_bytes_total =
              config_.max_buffered_output_bytes_total,
          .request_timeout = milliseconds{static_cast<milliseconds::rep>(
              config_.request_timeout_ms)},
          .stall_timeout = milliseconds{static_cast<milliseconds::rep>(
              config_.stall_timeout_ms)},
          .log_progress = config_.log_progress,
      },
      speculative_,
      TextDiskCacheConfig{
          .directory = config_.cache_disk_directory,
          .capacity_bytes = config_.cache_disk_bytes,
          .staging_capacity_bytes = config_.cache_disk_staging_bytes,
          .model_artifact_fingerprint = {},
          .max_age = config_.cache_disk_max_age,
      },
      config_.vision_model_path, config_.cache_ram, config_.enable_yarn,
      [&](const ext::TextProvider& provider, const core::GgufReader*,
          ext::TextRunnerOptions* options, std::string* error) {
        try {
          options->lora = config_.lora;
          options->provider_options = SelectProviderOptions(
              context_.registry(), context_.provider_options().command,
              provider_options, provider.id);
          for (const auto& info : context_.registry().Providers()) {
            if (info.id == provider.id)
              provider_uses_hip_ = info.uses_hip;
          }
          ApplySpeculativeSettings(
              ResolveSpeculativeSettings(provider, speculative_backend_, {}),
              &options->speculative);
          speculative_ = options->speculative;
          return true;
        } catch (const std::invalid_argument& exception) {
          *error = exception.what();
          return false;
        }
      },
      [this](double progress, std::string_view message) {
        if (loading_)
          loading_->SetProgress(progress, message);
      });
  if (loaded)
    *text = backend->model_id();
  return loaded;
}

void TextLaunch::SetDefaults(const GufoTextReasoning& reasoning) {
  ChatRequest request;
  request.reasoning.enabled = Choice(reasoning.enabled);
  request.reasoning.effort = Effort(reasoning.effort);
  request.reasoning.preserve_thinking = Choice(reasoning.preserve_thinking);
  if (reasoning.budget >= 0)
    request.reasoning.budget_tokens =
        static_cast<std::size_t>(reasoning.budget);

  // A copy: the launch still logs the names it was given.
  backend().set_model_ids(config_.served_model_names);
  backend().set_served_artifact(config_.model, config_.served_version);
  backend().set_sampling_defaults(
      config_.max_tokens < 0 ? 0 : static_cast<std::size_t>(config_.max_tokens),
      config_.sampling, config_.sampling_supplied);
  backend().set_reasoning_defaults(request.reasoning);
  const auto sampling =
      backend().sampling_defaults().Resolve(request.reasoning.enabled);
  const auto output = backend().initial_output_state(request);
  std::ostringstream line;
  line << "event=defaults thinking="
       << (output == TextGenerationBackend::InitialOutputState::kReasoning
               ? "on"
           : TextGenerationBackend::IsContent(output) ? "off"
                                                      : "auto")
       << " temperature=" << sampling.temperature << " top_k=" << sampling.top_k
       << " top_p=" << sampling.top_p << " min_p=" << sampling.min_p
       << " min_keep=" << sampling.min_keep << " seed=" << sampling.seed
       << " repeat_penalty=" << sampling.repeat_penalty
       << " repeat_last_n=" << sampling.repeat_last_n
       << " frequency_penalty=" << sampling.frequency_penalty
       << " presence_penalty=" << sampling.presence_penalty;
  Logger::Info("sampling", line.str());
}

std::optional<ServeResult> TextLaunch::Run() {
  speculative_backend_ = config_.speculative_backend;
  if (speculative_backend_.empty()) {
    speculative_backend_ = ImpliedSpeculativeBackend(config_.mtp_model_path,
                                                     config_.dflash_model_path,
                                                     config_.dspark_model_path);
  }
  std::vector<GufoServeBytes> names;
  for (const auto& name : config_.served_model_names)
    names.push_back(ServeBytes(name));
  const std::string tp_token_file = ServePathBytes(config_.tp_token_file);
  const auto& server = context_.server();
  const GufoTextLaunch options{
      .model = ServeBytes(config_.model),
      .served_names = names.data(),
      .served_name_count = names.size(),
      .host = ServeBytes(server.host),
      .port = server.port,
      .max_tokens = config_.max_tokens,
      .max_pending_requests = config_.max_pending_requests,
      .max_pending_requests_per_client =
          config_.max_pending_requests_per_client,
      .request_timeout_ms = config_.request_timeout_ms,
      .stall_timeout_ms = config_.stall_timeout_ms,
      .max_output_bytes = config_.max_output_bytes,
      .max_buffered_output_bytes = config_.max_buffered_output_bytes,
      .max_buffered_output_bytes_total =
          config_.max_buffered_output_bytes_total,
      .cache_disk = !config_.cache_disk_directory.empty(),
      .cache_disk_bytes = config_.cache_disk_bytes,
      .cache_events = config_.cache_events,
      .log_progress = config_.log_progress,
      .trace_path = ServeBytes(config_.trace_path),
      .reasoning_mode = ServeBytes(config_.reasoning_mode),
      .reasoning_effort = ServeBytes(config_.reasoning_effort),
      .preserve_thinking = ServeBytes(config_.preserve_thinking),
      .reasoning_budget = config_.reasoning_budget,
      .speculative_backend = ServeBytes(speculative_backend_),
      .dflash_model_path = ServeBytes(config_.dflash_model_path),
      .dspark_model_path = ServeBytes(config_.dspark_model_path),
      .mtp_model_path = ServeBytes(config_.mtp_model_path),
      .prefill_chunk_given = config_.prefill_chunk_given,
      .draft_tokens_given = config_.draft_tokens_given,
      .min_draft_tokens_given = config_.min_draft_tokens_given,
      .draft_policy_given = config_.draft_policy_given,
      .lora_given = config_.lora.Requested() || config_.lora.init_without_apply,
#if defined(GUFO_HAS_TP2)
      .tp_supported = true,
#else
      .tp_supported = false,
#endif
      .tp_world_size = config_.tp_world_size,
      .tp_rank = config_.tp_rank,
      .tp_bind = ServeBytes(config_.tp_bind),
      .tp_peer = ServeBytes(config_.tp_peer),
      .tp_token_file = ServeBytes(tp_token_file),
      .tp_transport = ServeBytes(config_.tp_transport),
      .tp_rdma_device = ServeBytes(config_.tp_rdma_device),
      .tp_rdma_port = config_.tp_rdma_port,
      .tp_gid_index_given = config_.tp_gid_index.has_value(),
      .tp_gid_index = config_.tp_gid_index.value_or(0),
      .tp_options_given = config_.tp_options_given,
  };
  const GufoServeHost serve = serve_host_.host();
  const GufoTextHost text = host();
  std::int32_t exit_code = 0;
  if (!gufo_text_launch(&serve, &text, &options, &exit_code))
    return serve_host_.Stopped(exit_code);
  serve_host_.Rethrow();
  return std::nullopt;
}

}  // namespace

std::optional<ServeResult> LaunchTextServer(ServeLaunchContext& context,
                                            TextServeConfig& config) {
  return TextLaunch(context, config).Run();
}

}  // namespace gufo::server
