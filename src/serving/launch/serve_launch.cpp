#include "src/serving/launch/serve_launch.hpp"

#include <gufo/api.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "gufo/ext/options.hpp"
#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/platform/os/shutdown_signal.hpp"
#include "src/runtime/diagnostics/gpu_queues.hpp"
#include "src/runtime/diagnostics/host_pin.hpp"
#include "src/runtime/diagnostics/kfd_refusal.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/api/api_host.hpp"
#include "src/serving/api/server_process.hpp"
#include "src/serving/audio/cpp/audio_service.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "src/serving/launch/serve_process.hpp"
#include "src/serving/text/model/cpp/text_model.hpp"

namespace gufo::server {
namespace {

// One launcher per modality; each lives with its serving context.
std::optional<ServeResult> Launch(ServeLaunchContext& context,
                                  TextServeConfig& config) {
  return LaunchTextServer(context, config);
}
std::optional<ServeResult> Launch(ServeLaunchContext& context,
                                  SpeechServeConfig& config) {
  return LaunchSpeechServer(context, config);
}
std::optional<ServeResult> Launch(ServeLaunchContext& context,
                                  ModelServeConfig& config) {
  return LaunchModelServer(context, config);
}

/// A refusal is no warning: container profiles often refuse, and only the
/// limit is the user's to raise.
void LogHostPinFailure(const platform::HostPinTrial& trial) noexcept {
  try {
    Logger::Log(diagnostics::HostPinHitsLimit(trial) ? LogLevel::kWarn
                                                     : LogLevel::kInfo,
                "memory", diagnostics::DescribeHostPinFailure(trial));
  } catch (const std::exception&) {
    // A log line never stops a load.
  }
}

ext::Capability CapabilityOf(const TextServeConfig& /*config*/) {
  return ext::Capability::kTextGeneration;
}
ext::Capability CapabilityOf(const SpeechServeConfig& config) {
  return config.tts ? ext::Capability::kSpeechSynthesis
                    : ext::Capability::kSpeechRecognition;
}
ext::Capability CapabilityOf(const ModelServeConfig& config) {
  return config.capability;
}

/// Why this server cannot run `model`, as far as its provider's metadata
/// tells; empty when it can.
std::string CheckModel(const ServeLaunchContext& context,
                       const ServeModelCheck& model,
                       const ServeModalityConfig& modality,
                       const ext::ParsedOptions& options) {
  const auto capability = std::visit(
      [](const auto& config) { return CapabilityOf(config); }, modality);
  const auto id = std::visit(
      [](const auto& config) {
        return std::filesystem::path(config.model).string();
      },
      modality);
  const auto lists = [](const std::vector<std::string>& names,
                        const std::string& name) {
    return std::ranges::find(names, name) != names.end();
  };
  const auto& registry = context.registry();
  bool known = false;
  for (const auto& info : registry.Providers()) {
    if (info.id != model.provider &&
        (info.extension != model.extension ||
         (!model.provider.empty() && !lists(info.model_ids, id))))
      continue;
    known = true;
    if (info.capability != capability)
      continue;
    if (!info.available)
      return "provider '" + info.id +
             "' is unavailable: " + info.unavailable_reason;
    // The repository's provider is chosen once its files are there.
    if (model.provider.empty())
      return {};
    if (const auto* text = std::get_if<TextServeConfig>(&modality)) {
      const auto& mode = text->speculative_backend;
      if (!mode.empty() && mode != "off" && !info.speculative.empty() &&
          !lists(info.speculative, mode))
        return "the model does not support --speculative " + mode;
    }
    try {
      if (!options.empty())
        ext::ValidateSelectedOptions(
            registry, context.provider_options().command, info, options);
    } catch (const std::invalid_argument& error) {
      return error.what();
    }
    return {};
  }
  const std::string& name =
      model.provider.empty() ? model.extension : model.provider;
  return known ? "this kind of server cannot run the model; '" + name +
                     "' serves another kind"
               : "this gufo has no provider for the model: '" + name +
                     "' is not built or not loaded";
}

}  // namespace

std::optional<ext::ParsedOptions> ServeLaunchContext::ParseProviderOptions()
    const {
  const std::vector<std::string_view> tokens(provider_options_.tokens.begin(),
                                             provider_options_.tokens.end());
  try {
    return ext::ParseOptions(registry_, provider_options_.command, tokens);
  } catch (const std::invalid_argument& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return std::nullopt;
  }
}

// Hardware queues are claimed on the first HIP dispatch and held for the
// lifetime of the process, so the budget is decided once per invocation,
// after the modality parser has armed the log threshold and before any
// model loads. It lives in `PrepareServerOptions` so the emitted
// `queue_budget` line already obeys `--log-level`. Help output loads nothing
// and returns before that point.
//
// `provider_hardware_queues` is the queue cap a speech provider declares in
// its metadata; zero keeps the modality default.
bool ServeLaunchContext::PrepareServerOptions(
    std::string_view subcommand, std::uint32_t provider_hardware_queues) {
  const GufoServeServerOptions options{
      .host = ServeBytes(server_.host),
      .port = server_.port,
      .log_level = server_.log_level
                       ? static_cast<std::int32_t>(*server_.log_level)
                       : -1,
      .session_count = server_.session_count,
      .max_connections = server_.max_connections,
      .max_request_bytes = server_.max_request_body_bytes,
      .verbose = server_.verbose,
  };
  // The log line of the options, or what is wrong with them.
  struct Text {
    std::string value;
    core::ffi::CallbackFailure failure;
  } text;
  const std::int32_t level = gufo_serve_check_options(
      &options,
      [](void* context, const std::uint8_t* data, std::size_t size) noexcept {
        core::ffi::Call<Text>(context, [&](Text& out) {
          out.value.assign(reinterpret_cast<const char*>(data), size);
        });
      },
      &text);
  text.failure.Rethrow();
  if (level < -1)
    throw std::runtime_error("the check of the server options failed");
  if (level < 0) {
    std::cerr << "Error: " << text.value << '\n';
    return false;
  }
  // Arm verbosity here: this runs after every server option is parsed and
  // before the first loader, cache or HTTP line is written, so one call sets
  // the level for all modalities.
  Logger::SetLevel(static_cast<LogLevel>(level));
  if (check_only_)
    return true;
  // The queue plan is applied only after a valid invocation is established,
  // and the `queue_budget` line is emitted now so an absolute threshold
  // (`--log-level=error`) suppresses this INFO startup diagnostic with the
  // rest of the boot sequence instead of leaking it before SetLevel ran.
  const auto profile = subcommand == "llm" ? diagnostics::QueueProfile::kText
                       : (subcommand == "tts" || subcommand == "asr")
                           ? diagnostics::QueueProfile::kAudio
                           : diagnostics::QueueProfile::kUnmeasured;
  const auto plan = diagnostics::PlanQueues(
      profile, diagnostics::QueryQueueCensus(sys_root_),
      std::getenv("GPU_MAX_HW_QUEUES"), provider_hardware_queues);
  diagnostics::ApplyQueuePlan(plan);
  Logger::Info("gpu", diagnostics::DescribeQueuePlan(subcommand, plan));
  if (plan.may_exceed_budget) {
    Logger::Warn("gpu", diagnostics::DescribeQueuePressure(plan));
  }
  diagnostics::LogKfdMapRefusal();
  // One line at most: when the trial passes, the first buffer that cannot be
  // pinned still tells.
  const auto pin = platform::TryPinHostPages(diagnostics::kHostPinTrialBytes);
  if (pin && !pin->pinned)
    LogHostPinFailure(*pin);
  else if (pin)
    platform::ReportNextPinFailure(LogHostPinFailure);
  // Deliberately emitted before the model opens: a load that fails or hangs
  // never reaches the INFO `event=listening` banner of the server, so
  // this is the only record of the resolved options and the armed threshold.
  // The overlap on the listener limits is intentional: the two lines mark
  // different points in the lifecycle at different tiers, so neither can
  // replace the other.
  Logger::Debug("server", text.value);
  return true;
}

ServeLaunchContext::ServeLaunchContext(const ext::Registry& registry,
                                       ServeServerConfig server,
                                       ServeProviderOptions provider_options,
                                       bool check_only)
    : registry_(registry),
      server_(std::move(server)),
      provider_options_(std::move(provider_options)),
      check_only_(check_only) {}

ServeLaunchContext::~ServeLaunchContext() = default;

GufoServedModel ServeLaunchContext::Served() {
  routes_ = std::make_unique<ApiHost>(
      ServedModels{
          .text = services_.backend ? services_.backend->backend() : nullptr,
          .tts = services_.tts,
          .asr = services_.asr,
          .embeddings = services_.model.embeddings,
          .rerank = services_.model.rerank,
          .decisions = services_.model.decisions,
          .media = services_.model.media,
          .images = services_.model.images,
          .video = services_.model.video},
      ApiLimits{.max_request_body_bytes = server_.max_request_body_bytes,
                .max_connections = server_.max_connections},
      [] { gufo_api_device_lost(&ServerProcess()); });
  const auto host = ServeBytes(server_.host);
  return {
      .routes = routes_->Table(),
      .config = {.host = host.data,
                 .host_len = host.len,
                 .port = server_.port,
                 .max_request_body_bytes = server_.max_request_body_bytes,
                 .max_connections = server_.max_connections,
                 .sse_heartbeat_interval_ms = 15'000,
                 // Bounded, so a pooled client rotates its sockets and an idle
                 // one cannot hold a connection for long. The idle limit is
                 // longer than the clients' own, 5 s in httpx (the OpenAI SDK)
                 // and 15 s in aiohttp: with an equal one, a client can send a
                 // request on a connection that the server is just closing.
                 .keep_alive = 1,
                 .keep_alive_idle_timeout_ms = 20'000,
                 .max_requests_per_connection = 100,
                 .write_stall_timeout_ms = 0},
      .process = ServerProcess(),
      .context = &services_,
      .device_lost = [](void* context) noexcept -> bool {
        const auto& backend = static_cast<ServeServices*>(context)->backend;
        return backend != nullptr && backend->device_lost();
      },
      // The pair watch ends before the backend goes, here or, when the server
      // failed to start, as the services are destroyed.
      // Only a server that stopped normally makes a TP rank 0 tell rank 1 it
      // stopped, so rank 1 exits cleanly; a server that failed to start, or a
      // signal before it serves (the default action then), sends no goodbye,
      // and rank 1 exits as for a lost peer.
      .stopped =
          [](void* context) noexcept {
            auto& services = *static_cast<ServeServices*>(context);
            services.tp_watch = {};
            if (services.backend != nullptr)
              services.backend->end_tp_pair();
          },
  };
}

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

LoadedServer::LoadedServer(const ext::Registry& registry, ServeConfig config)
    : config_(std::move(config)),
      context_(registry, std::move(config_.server),
               std::move(config_.provider_options),
               config_.check_only.has_value()) {}

std::optional<ServeResult> LoadedServer::Load() {
  if (config_.check_only) {
    const auto options = context_.ParseProviderOptions();
    if (!options)
      return ServeResult{.exit_code = 2};
    if (const auto error = CheckModel(context_, *config_.check_only,
                                      config_.modality, *options);
        !error.empty()) {
      std::cerr << "Error: " << error << '\n';
      return ServeResult{.exit_code = 2};
    }
  }
  return std::visit(
      [this](auto& modality) { return Launch(context_, modality); },
      config_.modality);
}

}  // namespace gufo::server
