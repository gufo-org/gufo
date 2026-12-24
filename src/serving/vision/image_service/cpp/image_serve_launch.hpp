#ifndef GUFO_SERVING_VISION_IMAGE_SERVE_LAUNCH_HPP_
#define GUFO_SERVING_VISION_IMAGE_SERVE_LAUNCH_HPP_

// `gufo serve` for the image modality: its configuration and launcher,
// run by `RunServer` (src/serving/launch/serve_launch.hpp).
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "src/serving/launch/serve_config.hpp"
#include "src/serving/vision/image_service/cpp/image_service.hpp"

namespace gufo::server {

/// `gufo serve image`.
struct ImageServeConfig {
  std::filesystem::path model;
  std::vector<std::string> served_model_names;
  ImageLoraOptions loras;
  int steps_default{0};
};

class ServeLaunchContext;

/// Validates `config`, parses the provider options and loads the image
/// services into `context`; nullopt when the server should start, or the
/// result to return after the error was reported.
std::optional<ServeResult> LaunchImageServer(ServeLaunchContext& context,
                                             ImageServeConfig& config);

}  // namespace gufo::server

#endif  // GUFO_SERVING_VISION_IMAGE_SERVE_LAUNCH_HPP_
