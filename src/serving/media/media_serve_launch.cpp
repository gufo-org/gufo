#include "src/serving/media/media_serve_launch.hpp"

#include <chrono>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "gufo/ext/options.hpp"
#include "gufo/ext/registry.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "src/serving/launch/serve_process.hpp"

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
  auto provider_options = context.ParseProviderOptions();
  if (!provider_options)
    return ServeResult{.exit_code = 2};
  const std::string subcommand(MediaSubcommand(config.capability));
  if (!context.PrepareServerOptions(subcommand))
    return ServeResult{.exit_code = 2};
  if (config.model.empty()) {
    std::cerr << "Error: --model <DIR> is required for the " << subcommand
              << " server\n";
    return ServeResult{.exit_code = 2};
  }
  constexpr std::uint64_t kMaxTtlSeconds = 365ULL * 24 * 60 * 60;
  if (config.ttl_seconds == 0 || config.ttl_seconds > kMaxTtlSeconds) {
    std::cerr << "Error: --ttl must be between 1 and " << kMaxTtlSeconds
              << " seconds\n";
    return ServeResult{.exit_code = 2};
  }
  // Refuse a root another server holds before spending minutes loading.
  if (std::string root_error; !CheckMediaJobRoot(config.root, &root_error)) {
    std::cerr << "Error enabling the " << subcommand
              << " service: " << root_error << '\n';
    return ServeResult{.exit_code = 1};
  }
  if (context.check_only())
    return ServeResult{.exit_code = 0};
  const auto& registry = context.registry();
  const auto& names = config.served_model_names;
  MediaServiceOptions options{
      .storage_root = config.root,
      .ttl = std::chrono::seconds(config.ttl_seconds),
      .queue_capacity = 4,
      .model_id = PrimaryModelName(names),
      .default_model_id = {},
      .model_aliases = ModelAliases(names),
      .video_io = nullptr,
      .video_limits = {},
  };
  const auto validate = [&](const ext::ProviderInfo& info) {
    if (!provider_options->empty())
      ext::ValidateSelectedOptions(registry, Command(config.capability), info,
                                   *provider_options);
  };
  ModelLoadLog load_log(std::string(CapabilityName(config.capability)),
                        config.model);
  std::string provider_id;
  try {
    std::shared_ptr<MediaService> service;
    switch (config.capability) {
      case MediaCapability::kAudioGeneration: {
        const auto [provider, info] =
            Select(registry, config.capability, config.model,
                   &experimental::FindAudioGenerationProvider);
        if (provider == nullptr)
          throw std::invalid_argument("no audio_generation provider claims " +
                                      config.model.string());
        validate(*info);
        provider_id = provider->id;
        options.default_model_id = provider->id;
        service = std::make_shared<MediaService>(
            Create<experimental::AudioGenerationProvider,
                   experimental::AudioGenerationRunner>(*provider, config.model,
                                                        *provider_options),
            std::move(options));
        break;
      }
      case MediaCapability::kFramePostprocess: {
        const auto [provider, info] =
            Select(registry, config.capability, config.model,
                   &experimental::FindFramePostprocessProvider);
        if (provider == nullptr)
          throw std::invalid_argument("no frame_postprocess provider claims " +
                                      config.model.string());
        validate(*info);
        provider_id = provider->id;
        options.default_model_id = provider->id;
        service = std::make_shared<MediaService>(
            Create<experimental::FramePostprocessProvider,
                   experimental::FramePostprocessRunner>(
                *provider, config.model, *provider_options),
            std::move(options));
        break;
      }
      case MediaCapability::kObjectGeneration: {
        const auto [provider, info] =
            Select(registry, config.capability, config.model,
                   &experimental::FindObjectGenerationProvider);
        if (provider == nullptr)
          throw std::invalid_argument("no object_generation provider claims " +
                                      config.model.string());
        validate(*info);
        provider_id = provider->id;
        options.default_model_id = provider->id;
        service = std::make_shared<MediaService>(
            Create<experimental::ObjectGenerationProvider,
                   experimental::ObjectGenerationRunner>(
                *provider, config.model, *provider_options),
            std::move(options));
        break;
      }
    }
    if (!service->ready()) {
      std::cerr << "Error enabling the " << subcommand
                << " service: " << service->initialization_error() << '\n';
      return ServeResult{.exit_code = 1};
    }
    context.services().media = std::move(service);
  } catch (const std::invalid_argument& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return ServeResult{.exit_code = 2};
  } catch (const std::exception& error) {
    std::cerr << "Error loading " << subcommand << " model: " << error.what()
              << '\n';
    return ServeResult{.exit_code = 1};
  }
  load_log.Complete("model=" + context.services().media->model_id() +
                    " provider=" + provider_id + " experimental=true");
  return std::nullopt;
}

}  // namespace gufo::server
