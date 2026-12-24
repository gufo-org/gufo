#include "src/serving/launch/serve_launch.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "gufo/ext/options.hpp"
#include "src/platform/os/shutdown_signal.hpp"
#include "src/runtime/diagnostics/gpu_queues.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/api/api_routes.hpp"
#include "src/serving/audio/cpp/asr_service.hpp"
#include "src/serving/audio/cpp/tts_service.hpp"
#include "src/serving/decision/cpp/decision_service.hpp"
#include "src/serving/embed/cpp/embedding_service.hpp"
#include "src/serving/embed/cpp/rerank_service.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "src/serving/launch/serve_process.hpp"
#include "src/serving/media/media_service/cpp/media_service.hpp"
#include "src/serving/text/inference_backend.hpp"
#include "src/serving/vision/image_service/cpp/image_service.hpp"
#include "src/serving/vision/video_jobs/cpp/video_jobs.hpp"

namespace gufo::server {
namespace {

// One launcher per modality; each lives with its serving context.
std::optional<ServeResult> Launch(ServeLaunchContext& context,
                                  TextServeConfig& config) {
  return LaunchTextServer(context, config);
}
std::optional<ServeResult> Launch(ServeLaunchContext& context,
                                  VideoServeConfig& config) {
  return LaunchVideoServer(context, config);
}
std::optional<ServeResult> Launch(ServeLaunchContext& context,
                                  ImageServeConfig& config) {
  return LaunchImageServer(context, config);
}
std::optional<ServeResult> Launch(ServeLaunchContext& context,
                                  SpeechServeConfig& config) {
  return LaunchSpeechServer(context, config);
}
std::optional<ServeResult> Launch(ServeLaunchContext& context,
                                  EmbeddingServeConfig& config) {
  return LaunchEmbeddingServer(context, config);
}
std::optional<ServeResult> Launch(ServeLaunchContext& context,
                                  DecisionServeConfig& config) {
  return LaunchDecisionServer(context, config);
}
std::optional<ServeResult> Launch(ServeLaunchContext& context,
                                  RerankServeConfig& config) {
  return LaunchRerankServer(context, config);
}
std::optional<ServeResult> Launch(ServeLaunchContext& context,
                                  MediaServeConfig& config) {
  return LaunchMediaServer(context, config);
}

ext::Capability CapabilityOf(const TextServeConfig& /*config*/) {
  return ext::Capability::kTextGeneration;
}
ext::Capability CapabilityOf(const VideoServeConfig& /*config*/) {
  return ext::Capability::kVideoGeneration;
}
ext::Capability CapabilityOf(const ImageServeConfig& /*config*/) {
  return ext::Capability::kImageGeneration;
}
ext::Capability CapabilityOf(const SpeechServeConfig& config) {
  return config.tts ? ext::Capability::kSpeechSynthesis
                    : ext::Capability::kSpeechRecognition;
}
ext::Capability CapabilityOf(const EmbeddingServeConfig& /*config*/) {
  return ext::Capability::kEmbeddings;
}
ext::Capability CapabilityOf(const DecisionServeConfig& /*config*/) {
  return ext::Capability::kDecision;
}
ext::Capability CapabilityOf(const RerankServeConfig& /*config*/) {
  return ext::Capability::kRerank;
}
ext::Capability CapabilityOf(const MediaServeConfig& config) {
  return MediaProviderCapability(config.capability);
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

ServeResult ServeLaunchContext::Serve() {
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
      services_.rerank, services_.media);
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
  // Once the server started, however serving ends (a device loss exits
  // first), no pair watch outlives it or holds the backend as it goes. Only
  // a server that stopped normally makes a TP rank 0 tell rank 1 it stopped,
  // so rank 1 exits cleanly; a server that failed to start or threw, or a
  // signal before it serves (the default action then), sends no goodbye, and
  // rank 1 exits as for a lost peer.
  struct EndTpPair {
    ServeServices& services;
    bool stopped{false};
    ~EndTpPair() {
      services.tp_watch = {};
      if (stopped && services.backend != nullptr)
        services.backend->end_tp_pair();
    }
  } end_tp_pair{services_};
  try {
    server.run(/*handle_signals=*/true);
  } catch (...) {
    exit_if_device_lost();
    throw;
  }
  exit_if_device_lost();
  end_tp_pair.stopped = true;
  return ServeResult{.exit_code = 0};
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

ServeResult RunServer(const ext::Registry& registry, ServeConfig config) {
  ServeLaunchContext context(registry, std::move(config.server),
                             std::move(config.provider_options),
                             config.check_only.has_value());
  if (config.check_only) {
    const auto options = context.ParseProviderOptions();
    if (!options)
      return ServeResult{.exit_code = 2};
    if (const auto error =
            CheckModel(context, *config.check_only, config.modality, *options);
        !error.empty()) {
      std::cerr << "Error: " << error << '\n';
      return ServeResult{.exit_code = 2};
    }
  }
  if (const auto result = std::visit(
          [&context](auto& modality) { return Launch(context, modality); },
          config.modality)) {
    return *result;
  }
  return context.Serve();
}

}  // namespace gufo::server
