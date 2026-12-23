#ifndef GUFO_SERVING_EMBED_EMBED_SERVE_LAUNCH_HPP_
#define GUFO_SERVING_EMBED_EMBED_SERVE_LAUNCH_HPP_

// `gufo serve` for the embedding and rerank modalities: their configurations
// and launchers, run by `RunServer` (src/serving/launch/serve_launch.hpp).
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "src/serving/launch/serve_config.hpp"

namespace gufo::server {

/// `gufo serve embedding`.
struct EmbeddingServeConfig {
  std::filesystem::path model;
  std::vector<std::string> served_model_names;
  std::string default_prompt_name;
};

/// `gufo serve rerank`.
struct RerankServeConfig {
  std::filesystem::path model;
  std::vector<std::string> served_model_names;
};

class ServeLaunchContext;

/// Validates `config`, parses the provider options and loads the embedding
/// service into `context`; nullopt when the server should start, or the
/// result to return after the error was reported.
std::optional<ServeResult> LaunchEmbeddingServer(ServeLaunchContext& context,
                                                 EmbeddingServeConfig& config);

/// As LaunchEmbeddingServer, for the rerank service.
std::optional<ServeResult> LaunchRerankServer(ServeLaunchContext& context,
                                              RerankServeConfig& config);

}  // namespace gufo::server

#endif  // GUFO_SERVING_EMBED_EMBED_SERVE_LAUNCH_HPP_
