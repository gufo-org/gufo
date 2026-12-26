#ifndef GUFO_SERVING_LAUNCH_SERVE_LAUNCH_HPP_
#define GUFO_SERVING_LAUNCH_SERVE_LAUNCH_HPP_

// `gufo serve` after its command line is parsed: one plain configuration in,
// a loaded model out. The CLI (src/cli/dispatch/src/serve, through
// src/serving/program/model/cpp/serve_request.cpp) parses options, prints help
// and runs the HTTP server; validating the parsed values and loading the model
// happen here. The configuration holds only strings, numbers, enums and lists,
// so a front end in another language can fill it.
#include <optional>
#include <variant>

#include "gufo/ext/registry.hpp"
#include "src/serving/audio/cpp/speech_serve_launch.hpp"
#include "src/serving/launch/model_serve_launch.hpp"
#include "src/serving/launch/serve_config.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "src/serving/text/launch/cpp/text_serve_launch.hpp"

namespace gufo::server {

using ServeModalityConfig =
    std::variant<TextServeConfig, SpeechServeConfig, ModelServeConfig>;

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

/// A server from its configuration to the unloading of its model. Errors are
/// written to stderr as `Error: ...`; exit status 2 is a usage error, 1 a load
/// failure. `registry` holds the built-in and installed extensions.
class LoadedServer {
public:
  LoadedServer(const ext::Registry& registry, ServeConfig config);

  /// Validates the configuration and loads the model. A result when there is
  /// nothing to serve: after an error, or with `check_only`, which finds the
  /// first error that needs no model file without touching the GPU.
  std::optional<ServeResult> Load();

  /// What the Rust server (gufo/api.h) serves; valid while this lives.
  GufoServedModel Served() { return context_.Served(); }

private:
  ServeConfig config_;
  ServeLaunchContext context_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVING_LAUNCH_SERVE_LAUNCH_HPP_
