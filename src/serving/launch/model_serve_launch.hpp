#ifndef GUFO_SERVING_LAUNCH_MODEL_SERVE_LAUNCH_HPP_
#define GUFO_SERVING_LAUNCH_MODEL_SERVE_LAUNCH_HPP_

// The servers whose service belongs to the Rust command: C++ opens the model
// and runs its requests.
#include <gufo/serve_host.h>

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "gufo/ext/video.hpp"
#include "src/serving/launch/serve_config.hpp"

namespace gufo::server {

/// `gufo serve embedding`, `rerank`, `decision` and `image`, and the media
/// servers.
struct ModelServeConfig {
  ext::Capability capability;
  std::filesystem::path model;
  /// Starts a GufoDecisionService, a GufoImageService, a GufoMediaService, a
  /// GufoVideoJobs, or else a GufoEmbedService. Outlives the server.
  const GufoServeLaunch* launch;
  std::string served_model_name;
  /// Of a decision model.
  std::string projector;
  /// 0 without --context: the model's own default.
  std::size_t context = 0;
  /// Of a video model.
  std::filesystem::path manifest;
  std::vector<ext::VideoLora> loras;
};

class ServeLaunchContext;

/// Runs the launch and puts the model it opened into `context`; nullopt when
/// the server should start, or the result to return after the error was
/// reported.
std::optional<ServeResult> LaunchModelServer(ServeLaunchContext& context,
                                             ModelServeConfig& config);

}  // namespace gufo::server

#endif  // GUFO_SERVING_LAUNCH_MODEL_SERVE_LAUNCH_HPP_
