#ifndef GUFO_SERVING_LAUNCH_SERVE_LAUNCH_CONTEXT_HPP_
#define GUFO_SERVING_LAUNCH_SERVE_LAUNCH_CONTEXT_HPP_

// What a modality launcher (src/serving/**/*_serve_launch.cpp)
// receives from `RunServer`: the registry, the shared server options, the
// provider options from the command line and the services it loads.
#include <gufo/api.h>
#include <gufo/serve_host.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "gufo/ext/options.hpp"
#include "gufo/ext/registry.hpp"
#include "src/serving/launch/serve_config.hpp"

namespace gufo::server {

class AsrService;
class ImageService;
class InferenceBackend;
class MediaService;
class TtsService;
class VideoJobService;

/// A model whose Rust service belongs to the serve command. The table of its
/// kind has a service.
struct OwnedModel {
  struct Release {
    void operator()(const GufoServeLaunch* launch) const noexcept {
      launch->release(launch->context);
    }
  };

  std::shared_ptr<void> runner;
  /// Drops the service, before `runner` goes.
  std::unique_ptr<const GufoServeLaunch, Release> service;
  GufoApiModelRunner embeddings{};
  GufoApiModelRunner rerank{};
  GufoApiDecisionRunner decisions{};
};

/// The services one modality loads; the server answers for whichever are set.
struct ServeServices {
  std::shared_ptr<InferenceBackend> backend;
  std::shared_ptr<VideoJobService> video_jobs;
  std::shared_ptr<TtsService> tts;
  std::shared_ptr<AsrService> asr;
  std::shared_ptr<ImageService> images;
  OwnedModel model;
  std::shared_ptr<MediaService> media;
  /// TP=2 rank 0: the watch that exits once the pair broke. It holds the
  /// backend only while it checks it; Serve stops and joins it first.
  std::jthread tp_watch;
};

class ServeLaunchContext {
public:
  ServeLaunchContext(const ext::Registry& registry, ServeServerConfig server,
                     ServeProviderOptions provider_options,
                     bool check_only = false)
      : registry_(registry),
        server_(std::move(server)),
        provider_options_(std::move(provider_options)),
        check_only_(check_only) {}

  /// The launcher returns status 0 once every check that needs no model file
  /// passed.
  bool check_only() const { return check_only_; }

  const ext::Registry& registry() const { return registry_; }
  const ServeServerConfig& server() const { return server_; }
  const ServeProviderOptions& provider_options() const {
    return provider_options_;
  }
  ServeServices& services() { return services_; }

  /// The provider options given on the command line, parsed against the
  /// registry; nullopt after reporting a usage error.
  std::optional<ext::ParsedOptions> ParseProviderOptions() const;

  /// Validates the server options, arms the log level and applies the GPU
  /// queue plan; false after reporting a usage error.
  bool PrepareServerOptions(std::string_view subcommand,
                            std::uint32_t provider_hardware_queues = 0);

  /// Serves the loaded services until shutdown.
  ServeResult Serve();

private:
  const ext::Registry& registry_;
  ServeServerConfig server_;
  ServeProviderOptions provider_options_;
  bool check_only_;
  ServeServices services_;
};

// The primary served ID, or empty when the caller supplies none and the
// service default applies.
inline std::string PrimaryModelName(const std::vector<std::string>& names) {
  return names.empty() ? std::string() : names.front();
}

// The accepted aliases after the primary ID.
inline std::vector<std::string> ModelAliases(
    const std::vector<std::string>& names) {
  if (names.size() <= 1)
    return {};
  return {names.begin() + 1, names.end()};
}

}  // namespace gufo::server

#endif  // GUFO_SERVING_LAUNCH_SERVE_LAUNCH_CONTEXT_HPP_
