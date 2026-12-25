#ifndef GUFO_SERVING_LAUNCH_SERVE_LAUNCH_CONTEXT_HPP_
#define GUFO_SERVING_LAUNCH_SERVE_LAUNCH_CONTEXT_HPP_

// What a modality launcher (src/serving/**/*_serve_launch.cpp)
// receives from `LoadedServer`: the registry, the shared server options, the
// provider options from the command line and the services it loads.
#include <gufo/api.h>
#include <gufo/serve_host.h>

#include <cstdint>
#include <filesystem>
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

class ApiHost;
class AsrService;
class InferenceBackend;
class TtsService;

/// A model whose Rust service belongs to the serve command; its kind has the
/// service.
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
  const GufoMediaService* media{};
  const GufoImageService* images{};
  const GufoVideoJobs* video{};
};

/// The services one modality loads; the server answers for whichever are set.
struct ServeServices {
  std::shared_ptr<InferenceBackend> backend;
  std::shared_ptr<TtsService> tts;
  std::shared_ptr<AsrService> asr;
  OwnedModel model;
  /// TP=2 rank 0: the watch that exits once the pair broke. It holds the
  /// backend only while it checks it; it ends first, after a normal stop in
  /// `Served().stopped`, otherwise as the services go.
  std::jthread tp_watch;
};

class ServeLaunchContext {
public:
  ServeLaunchContext(const ext::Registry& registry, ServeServerConfig server,
                     ServeProviderOptions provider_options,
                     bool check_only = false);
  ~ServeLaunchContext();
  ServeLaunchContext(const ServeLaunchContext&) = delete;
  ServeLaunchContext& operator=(const ServeLaunchContext&) = delete;
  ServeLaunchContext(ServeLaunchContext&&) = delete;
  ServeLaunchContext& operator=(ServeLaunchContext&&) = delete;

  /// The launcher returns status 0 once every check that needs no model file
  /// passed.
  bool check_only() const { return check_only_; }

  const ext::Registry& registry() const { return registry_; }
  const ServeServerConfig& server() const { return server_; }
  const ServeProviderOptions& provider_options() const {
    return provider_options_;
  }
  ServeServices& services() { return services_; }

  /// Where the queue plan counts the GPU queues in use. A test sets it, as
  /// other processes change the machine's count at any time.
  void set_sys_root(std::filesystem::path root) { sys_root_ = std::move(root); }

  /// The provider options given on the command line, parsed against the
  /// registry; nullopt after reporting a usage error.
  std::optional<ext::ParsedOptions> ParseProviderOptions() const;

  /// Validates the server options, arms the log level and applies the GPU
  /// queue plan; false after reporting a usage error.
  bool PrepareServerOptions(std::string_view subcommand,
                            std::uint32_t provider_hardware_queues = 0);

  /// The loaded services for the Rust server; valid while this lives.
  GufoServedModel Served();

private:
  const ext::Registry& registry_;
  ServeServerConfig server_;
  ServeProviderOptions provider_options_;
  bool check_only_;
  std::filesystem::path sys_root_{"/sys"};
  ServeServices services_;
  /// The routes of `Served`, which use the services.
  std::unique_ptr<ApiHost> routes_;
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
