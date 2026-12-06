#ifndef GUFO_SERVING_DECISION_DECISION_SERVE_LAUNCH_HPP_
#define GUFO_SERVING_DECISION_DECISION_SERVE_LAUNCH_HPP_

// `gufo serve` for the decision modality: its configuration and launcher,
// run by `RunServer` (src/serving/launch/serve_launch.hpp).
#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "src/serving/launch/serve_config.hpp"

namespace gufo::server {

/// `gufo serve decision`.
struct DecisionServeConfig {
  std::filesystem::path model;
  std::filesystem::path mmproj;
  std::vector<std::string> served_model_names;
  std::size_t context = 8192;
};

class ServeLaunchContext;

/// Validates `config`, parses the provider options and loads the decision
/// services into `context`; nullopt when the server should start, or the
/// result to return after the error was reported.
std::optional<ServeResult> LaunchDecisionServer(ServeLaunchContext& context,
                                                DecisionServeConfig& config);

}  // namespace gufo::server

#endif  // GUFO_SERVING_DECISION_DECISION_SERVE_LAUNCH_HPP_
