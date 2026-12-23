#ifndef GUFO_SERVING_LAUNCH_SERVE_LAUNCH_HPP_
#define GUFO_SERVING_LAUNCH_SERVE_LAUNCH_HPP_

// `gufo serve` after its command line is parsed: one plain configuration in,
// one exit status out. The CLI (src/cli/dispatch/src/serve, through
// src/cli/serve/serve_request.cpp) parses options and prints help;
// everything from validating the parsed values to the HTTP server's last
// request runs here. The configuration holds only strings, numbers, enums
// and lists, so a front end in another language can fill it.
#include <variant>

#include "gufo/ext/registry.hpp"
#include "src/serving/audio/cpp/speech_serve_launch.hpp"
#include "src/serving/decision/cpp/decision_serve_launch.hpp"
#include "src/serving/embed/cpp/embed_serve_launch.hpp"
#include "src/serving/launch/serve_config.hpp"
#include "src/serving/media/media_service/cpp/media_serve_launch.hpp"
#include "src/serving/text/launch/cpp/text_serve_launch.hpp"
#include "src/serving/vision/image_service/cpp/image_serve_launch.hpp"
#include "src/serving/vision/video_serve_launch.hpp"

namespace gufo::server {

using ServeModalityConfig =
    std::variant<TextServeConfig, VideoServeConfig, ImageServeConfig,
                 SpeechServeConfig, EmbeddingServeConfig, DecisionServeConfig,
                 RerankServeConfig, MediaServeConfig>;

struct ServeConfig {
  ServeServerConfig server;
  ServeProviderOptions provider_options;
  ServeModalityConfig modality;
  /// Only check the configuration, before its model is downloaded.
  std::optional<ServeModelCheck> check_only;
};

/// Makes stdout and stderr unbuffered and installs the handlers that name a
/// fatal signal or an uncaught exception in the log. Call first, before the
/// command line is parsed.
void PrepareServeProcess();

/// Validates `config`, loads the model and serves until shutdown. Errors are
/// written to stderr as `Error: ...`; exit status 2 is a usage error, 1 a load
/// or start failure, and 75 a lost GPU device. `registry` holds the built-in
/// and installed extensions.
///
/// With `check_only`, returns status 0 or the first error that needs no model
/// file, without touching the GPU or opening a listener.
ServeResult RunServer(const ext::Registry& registry, ServeConfig config);

}  // namespace gufo::server

#endif  // GUFO_SERVING_LAUNCH_SERVE_LAUNCH_HPP_
