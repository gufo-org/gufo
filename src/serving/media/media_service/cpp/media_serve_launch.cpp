#include "src/serving/media/media_service/cpp/media_serve_launch.hpp"

#include <exception>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "gufo/ext/options.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"
#include "src/serving/media/media_service/cpp/media_host.hpp"

namespace gufo::server {
namespace {

namespace experimental = ext::experimental;

// The first available provider of the capability, in registry order, whose
// probe claims the model.
template<typename Provider>
std::pair<const Provider*, const ext::ProviderInfo*> Select(
    const ext::Registry& registry, ext::Capability capability,
    const std::string& model, const Provider* (*find)(std::string_view)) {
  for (const auto& info : registry.Providers()) {
    if (!info.available || info.capability != capability)
      continue;
    const Provider* provider = find(info.id);
    if (provider != nullptr && provider->probe && provider->probe(model))
      return {provider, &info};
  }
  return {nullptr, nullptr};
}

template<typename Runner, typename Provider>
std::unique_ptr<Runner> Create(const Provider& provider,
                               const std::string& model,
                               const ext::ParsedOptions& options) {
  std::string error;
  if (provider.resolve && !provider.resolve(model, &error))
    throw std::runtime_error(error.empty() ? "model artifacts are incomplete"
                                           : error);
  if (!provider.create)
    throw std::runtime_error("provider " + provider.id +
                             " cannot run in this build");
  auto runner =
      provider.create({.model_root = model, .options = options}, &error);
  if (!runner)
    throw std::runtime_error(error.empty() ? "the runner failed to load"
                                           : error);
  return runner;
}

// Runs a step that returns its result; writes that or why it failed.
template<typename Body>
int Answer(GufoServeWriteFn write, void* write_ctx, const Body& body) noexcept {
  const auto say = [&](std::string_view text) {
    const auto bytes = ServeBytes(text);
    write(write_ctx, bytes.data, bytes.len);
  };
  try {
    say(body());
    return GUFO_MEDIA_OPENED;
  } catch (const std::invalid_argument& error) {
    say(error.what());
    return GUFO_MEDIA_OPEN_INVALID;
  } catch (const std::exception& error) {
    say(error.what());
  } catch (...) {
    say("unknown failure");
  }
  return GUFO_MEDIA_OPEN_FAILED;
}

}  // namespace

// Throws std::invalid_argument when no provider claims the model or the
// provider options do not fit it.
template<typename Runner, typename Provider>
std::string MediaLaunch::Choose(std::string_view command,
                                std::string_view capability,
                                const Provider* (*find)(std::string_view)) {
  const auto [provider, info] =
      Select(registry_, capability_, root_.string(), find);
  if (provider == nullptr)
    throw std::invalid_argument("no " + std::string(capability) +
                                " provider claims " + root_.string());
  if (const auto& options = host_.provider_options(); !options.empty())
    ext::ValidateSelectedOptions(registry_, command, *info, options);
  load_ = [this, provider = provider] {
    return std::make_shared<MediaModel>(
        Create<Runner>(*provider, root_.string(), host_.provider_options()));
  };
  return provider->id;
}

std::string MediaLaunch::Choose() {
  if (capability_ == ext::Capability::kAudioGeneration)
    return Choose<MediaModel::AudioRunner>(
        experimental::kAudioGenerationServeCommand, "audio_generation",
        &experimental::FindAudioGenerationProvider);
  if (capability_ == ext::Capability::kFramePostprocess)
    return Choose<MediaModel::FrameRunner>(
        experimental::kFramePostprocessServeCommand, "frame_postprocess",
        &experimental::FindFramePostprocessProvider);
  return Choose<MediaModel::ObjectRunner>(
      experimental::kObjectGenerationServeCommand, "object_generation",
      &experimental::FindObjectGenerationProvider);
}

GufoMediaHost MediaLaunch::host() {
  auto host = MediaJobsHost();
  host.context = this;
  host.select_provider = [](void* context, GufoServeWriteFn write,
                            void* write_ctx) noexcept {
    return Answer(write, write_ctx,
                  [&] { return static_cast<MediaLaunch*>(context)->Choose(); });
  };
  host.open_model = [](void* context, GufoMediaModelFn opened, void* out,
                       GufoServeWriteFn set_error, void* error_ctx) noexcept {
    return Answer(set_error, error_ctx, [&] {
      auto& self = *static_cast<MediaLaunch*>(context);
      auto model = self.load_();
      model->Pass(opened, out);
      *self.model_ = std::move(model);
      return std::string();
    });
  };
  return host;
}

}  // namespace gufo::server
