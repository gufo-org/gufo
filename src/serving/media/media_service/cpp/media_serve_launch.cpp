// The C++ side of the launch the gufo-media-service crate runs: it selects the
// provider and starts the service around the provider's runner.
#include "src/serving/media/media_service/cpp/media_serve_launch.hpp"

#include <gufo/media_service.h>

#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "gufo/ext/options.hpp"
#include "gufo/ext/registry.hpp"
#include "src/serving/launch/serve_host/cpp/serve_host.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "src/serving/media/media_service/cpp/media_abi.hpp"

namespace gufo::server {
namespace {

namespace experimental = ext::experimental;

std::string_view Command(MediaCapability capability) {
  switch (capability) {
    case MediaCapability::kAudioGeneration:
      return experimental::kAudioGenerationServeCommand;
    case MediaCapability::kFramePostprocess:
      return experimental::kFramePostprocessServeCommand;
    case MediaCapability::kObjectGeneration:
      return experimental::kObjectGenerationServeCommand;
  }
  return {};
}

// The first available provider of the capability, in registry order, whose
// probe claims the model.
template<typename Provider>
std::pair<const Provider*, const ext::ProviderInfo*> Select(
    const ext::Registry& registry, MediaCapability capability,
    const std::filesystem::path& model,
    const Provider* (*find)(std::string_view)) {
  for (const auto& info : registry.Providers()) {
    if (!info.available ||
        info.capability != MediaProviderCapability(capability))
      continue;
    const Provider* provider = find(info.id);
    if (provider != nullptr && provider->probe &&
        provider->probe(model.string()))
      return {provider, &info};
  }
  return {nullptr, nullptr};
}

template<typename Provider, typename Runner>
std::unique_ptr<Runner> Create(const Provider& provider,
                               const std::filesystem::path& model,
                               const ext::ParsedOptions& options) {
  std::string error;
  if (provider.resolve && !provider.resolve(model.string(), &error))
    throw std::runtime_error(error.empty() ? "model artifacts are incomplete"
                                           : error);
  if (!provider.create)
    throw std::runtime_error("provider " + provider.id +
                             " cannot run in this build");
  auto runner = provider.create(
      {.model_root = model.string(), .options = options}, &error);
  if (!runner)
    throw std::runtime_error(error.empty() ? "the runner failed to load"
                                           : error);
  return runner;
}

/// Loads the runner of the selected provider and the service around it.
using OpenService =
    std::function<std::shared_ptr<MediaService>(MediaServiceOptions options)>;

struct MediaLaunch {
  ServeLaunchContext& context;
  const MediaServeConfig& config;
  const ServeHost& host;
  std::string provider_id;
  OpenService open;
  core::ffi::CallbackFailure failure;

  // Throws std::invalid_argument when no provider claims the model or the
  // provider options do not fit it.
  template<typename Runner, typename Provider>
  void Choose(const Provider* (*find)(std::string_view)) {
    const auto& registry = context.registry();
    const auto [provider, info] =
        Select(registry, config.capability, config.model, find);
    if (provider == nullptr)
      throw std::invalid_argument(
          "no " + std::string(CapabilityName(config.capability)) +
          " provider claims " + config.model.string());
    const auto& options = host.provider_options();
    if (!options.empty())
      ext::ValidateSelectedOptions(registry, Command(config.capability), *info,
                                   options);
    provider_id = provider->id;
    open = [this, provider](MediaServiceOptions service_options) {
      return std::make_shared<MediaService>(
          Create<Provider, Runner>(*provider, config.model,
                                   host.provider_options()),
          std::move(service_options));
    };
  }

  void Choose() {
    switch (config.capability) {
      case MediaCapability::kAudioGeneration:
        return Choose<experimental::AudioGenerationRunner>(
            &experimental::FindAudioGenerationProvider);
      case MediaCapability::kFramePostprocess:
        return Choose<experimental::FramePostprocessRunner>(
            &experimental::FindFramePostprocessProvider);
      case MediaCapability::kObjectGeneration:
        return Choose<experimental::ObjectGenerationRunner>(
            &experimental::FindObjectGenerationProvider);
    }
  }

  GufoMediaOpen Open(std::string* text) {
    const auto& names = config.served_model_names;
    auto service = open({
        .storage_root = config.root,
        .ttl = std::chrono::seconds(config.ttl_seconds),
        .queue_capacity = 4,
        .model_id = PrimaryModelName(names),
        .default_model_id = provider_id,
        .model_aliases = ModelAliases(names),
        .video_io = nullptr,
        .video_limits = {},
    });
    if (!service->ready()) {
      *text = service->initialization_error();
      return GUFO_MEDIA_OPEN_NOT_READY;
    }
    *text = service->model_id();
    context.services().media = std::move(service);
    return GUFO_MEDIA_OPEN_OK;
  }
};

// Runs a step that writes its result or why it failed.
template<typename Body>
int Answer(void* context, GufoServeWriteFn write, void* write_ctx,
           Body&& body) noexcept {
  return core::ffi::Call<MediaLaunch>(
      context, static_cast<int>(GUFO_MEDIA_OPEN_FAILED),
      [&](MediaLaunch& self) {
        std::string text;
        GufoMediaOpen status = GUFO_MEDIA_OPEN_FAILED;
        try {
          status = body(self, &text);
        } catch (const std::invalid_argument& error) {
          text = error.what();
          status = GUFO_MEDIA_OPEN_INVALID;
        } catch (const std::exception& error) {
          text = error.what();
        }
        WriteText(write, write_ctx, text);
        return static_cast<int>(status);
      });
}

}  // namespace

ext::Capability MediaProviderCapability(MediaCapability capability) {
  switch (capability) {
    case MediaCapability::kAudioGeneration:
      return ext::Capability::kAudioGeneration;
    case MediaCapability::kFramePostprocess:
      return ext::Capability::kFramePostprocess;
    case MediaCapability::kObjectGeneration:
      return ext::Capability::kObjectGeneration;
  }
  return ext::Capability::kAudioGeneration;
}

std::string_view MediaSubcommand(MediaCapability capability) {
  switch (capability) {
    case MediaCapability::kAudioGeneration:
      return "audio-generation";
    case MediaCapability::kFramePostprocess:
      return "frame-postprocess";
    case MediaCapability::kObjectGeneration:
      return "object-generation";
  }
  return {};
}

std::optional<ServeResult> LaunchMediaServer(ServeLaunchContext& context,
                                             MediaServeConfig& config) {
  // Not opened through the host: a media load also ends as a usage error or
  // with a job store that does not start.
  ServeHost serve_host(context, {});
  MediaLaunch state{context, config, serve_host, {}, {}, {}};
  const std::string model = ServePathBytes(config.model);
  const GufoMediaLaunch launch{
      .model = ServeBytes(model),
      .ttl_seconds = config.ttl_seconds,
      .subcommand = ServeBytes(MediaSubcommand(config.capability)),
      .capability = ServeBytes(CapabilityName(config.capability)),
      .context = &state,
      .check_root =
          [](void* self, GufoServeWriteFn set_error, void* error_ctx) noexcept {
            return core::ffi::Call<MediaLaunch>(
                self, false, [&](MediaLaunch& launching) {
                  std::string error;
                  const bool usable =
                      CheckMediaJobRoot(launching.config.root, &error);
                  if (!usable)
                    WriteText(set_error, error_ctx, error);
                  return usable;
                });
          },
      .select_provider =
          [](void* self, GufoServeWriteFn write, void* write_ctx) noexcept {
            return Answer(self, write, write_ctx,
                          [](MediaLaunch& launching, std::string* text) {
                            launching.Choose();
                            *text = launching.provider_id;
                            return GUFO_MEDIA_OPEN_OK;
                          });
          },
      .open_service =
          [](void* self, GufoServeWriteFn write, void* write_ctx) noexcept {
            return Answer(self, write, write_ctx,
                          [](MediaLaunch& launching, std::string* text) {
                            return launching.Open(text);
                          });
          },
  };
  const GufoServeHost host = serve_host.host();
  std::int32_t exit_code = 0;
  const bool started = gufo_media_launch(&host, &launch, &exit_code);
  state.failure.Rethrow();
  if (!started)
    return serve_host.Stopped(exit_code);
  serve_host.Rethrow();
  return std::nullopt;
}

}  // namespace gufo::server
